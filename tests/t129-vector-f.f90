!-----------------------------------------------------------------------
      program test
      implicit none
      include 'ceed/fortran.h'

      integer ceed,err
      integer i,x,n
      integer*8 aoffset
      real*8 a(10)
      real*8 diff
      character arg*32

      call getarg(1,arg)

      call ceedinit(trim(arg)//char(0),ceed,err)

      n=10

      call ceedvectorcreate(ceed,n,x,err)

      do i=1,10
        a(i)=10+i
      enddo

      aoffset=0
      call ceedvectorsetarray(x,ceed_mem_host,ceed_copy_values,a,aoffset,err)

      call ceedvectorfilter(x,13d0,err)

      call ceedvectorgetarrayread(x,ceed_mem_host,a,aoffset,err)
      do i=1,10
        if (i<=3) then
          diff=a(i+aoffset)
        else
          diff=a(i+aoffset)-(10.0+i)
        endif
        if (abs(diff)>1.0D-15) then
! LCOV_EXCL_START
          write(*,*) 'Error in filtered array at index ',i,' computed: ',a(i+aoffset),' error: ',diff
! LCOV_EXCL_STOP
        endif
      enddo
      call ceedvectorrestorearrayread(x,a,aoffset,err)

      call ceedvectordestroy(x,err)
      call ceeddestroy(ceed,err)

      end
!-----------------------------------------------------------------------
