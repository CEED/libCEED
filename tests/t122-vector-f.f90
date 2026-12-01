!-----------------------------------------------------------------------
      program test
      implicit none
      include 'ceed/fortran.h'

      integer ceed,mtype,err
      integer i,x,y,w,n
      integer*8 aoffset,boffset
      real*8 a(10)
      real*8 b(10)
      real*8 diff
      character arg*32

      call getarg(1,arg)

      call ceedinit(trim(arg)//char(0),ceed,err)

      n=10

      call ceedvectorcreate(ceed,n,x,err)
      call ceedvectorcreate(ceed,n,y,err)
      call ceedvectorcreate(ceed,n,w,err)

      do i=1,10
        a(i)=i
      enddo

      aoffset=0
      call ceedvectorsetarray(x,ceed_mem_host,ceed_copy_values,a,aoffset,err)
      call ceedvectorsetarray(y,ceed_mem_host,ceed_copy_values,a,aoffset,err)

      ! Test multiplying two vectors into third
      call ceedvectorpointwisemult(w,x,y,err)
      call ceedvectorgetarrayread(w,ceed_mem_host,b,boffset,err)
      do i=1,10
        diff=b(i+boffset)-(i*i)
        if (abs(diff)>1.0D-15) then
! LCOV_EXCL_START
          write(*,*) 'Error in w = x .* y at index ',i,' computed: ',b(i+boffset),' error: ',diff
! LCOV_EXCL_STOP
        endif
      enddo
      call ceedvectorrestorearrayread(w,b,boffset,err)

      ! Test multiplying two vectors into one of the two
      call ceedvectorpointwisemult(w,w,y,err)
      call ceedvectorgetarrayread(w,ceed_mem_host,b,boffset,err)
      do i=1,10
        diff=b(i+boffset)-(i*i*i)
        if (abs(diff)>1.0D-15) then
! LCOV_EXCL_START
          write(*,*) 'Error in w = x .* y at index ',i,' computed: ',b(i+boffset),' error: ',diff
! LCOV_EXCL_STOP
        endif
      enddo
      call ceedvectorrestorearrayread(w,b,boffset,err)

      ! Test multiplying two vectors into one of the two
      call ceedvectorpointwisemult(w,x,w,err)
      call ceedvectorgetarrayread(w,ceed_mem_host,b,boffset,err)
      do i=1,10
        diff=b(i+boffset)-(i*i*i*i)
        if (abs(diff)>1.0D-15) then
! LCOV_EXCL_START
          write(*,*) 'Error in w = x .* y at index ',i,' computed: ',b(i+boffset),' error: ',diff
! LCOV_EXCL_STOP
        endif
      enddo
      call ceedvectorrestorearrayread(w,b,boffset,err)

      ! Test multiplying vector by itself and putting product into self
      call ceedgetpreferredmemtype(ceed,mtype,err)
      call ceedvectorsyncarray(y,mtype,err)
      call ceedvectorpointwisemult(y,y,y,err)
      call ceedvectorgetarrayread(y,ceed_mem_host,b,boffset,err)
      do i=1,10
        diff=b(i+boffset)-(i*i)
        if (abs(diff)>1.0D-15) then
! LCOV_EXCL_START
          write(*,*) 'Error in w = x .* y at index ',i,' computed: ',b(i+boffset),' error: ',diff
! LCOV_EXCL_STOP
        endif
      enddo
      call ceedvectorrestorearrayread(y,b,boffset,err)

      call ceedvectordestroy(x,err)
      call ceedvectordestroy(y,err)
      call ceedvectordestroy(w,err)
      call ceeddestroy(ceed,err)

      end
!-----------------------------------------------------------------------
